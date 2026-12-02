"""Shared builders used by train.py / predict.py / select_proxy.py."""
import os

from common.constants import PROXY_FOLDS, SEEN_CLASSES, UNSEEN_CLASSES
from common.utils import load_json


def load_stats(cfg):
    p = os.path.join(cfg.paths.splits_dir, "class_stats.json")
    st = load_json(p)
    assert set(st["seen_order"]) == set(SEEN_CLASSES) and set(st["unseen_order"]) == set(UNSEEN_CLASSES)
    return st


def class_setup(cfg, stats):
    """Returns dict(train_classes, hidden, val_classes, val_groups)."""
    seen = list(stats["seen_order"])
    if cfg.proxy.enabled:
        fold = cfg.proxy.fold
        assert fold in PROXY_FOLDS, f"proxy.fold must be one of {list(PROXY_FOLDS)}"
        hidden = list(PROXY_FOLDS[fold])
        train = [c for c in seen if c not in hidden]
        groups = {"seen": train, "unseen": [c for c in seen if c in hidden]}
    else:
        hidden = []
        train = seen
        groups = {"seen": seen}
    rare = [c for c in stats["rare"] if c in train]
    base = [c for c in stats["base"] if c in train]
    groups.update({"base": base, "rare": rare})
    return {"train_classes": train, "hidden": hidden, "val_classes": seen, "val_groups": groups}


def run_dir(cfg):
    return os.path.join(cfg.experiment.output_root, cfg.experiment.name, f"seed{cfg.experiment.seed}")


def model_input_size(cfg):
    from models.chexfound_vit import read_chexfound_config
    return int(cfg.image_encoder.get("image_size") or read_chexfound_config(cfg.paths.chexfound_config)["img_size"])


def h5_paths(cfg, split):
    return (os.path.join(cfg.paths.h5_dir, f"{split}_index.csv"), os.path.join(cfg.paths.h5_dir, f"{split}.h5"))
