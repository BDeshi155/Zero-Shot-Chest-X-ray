"""Tiny YAML config system: `_base_` inheritance + dotted CLI overrides (key.sub=value)."""
import argparse
import copy
import json
import os

import yaml


class Cfg(dict):
    """dict with attribute access (recursively)."""

    def __getattr__(self, k):
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return v

    def __setattr__(self, k, v):
        self[k] = v

    def get_path(self, dotted, default=None):
        cur = self
        for p in dotted.split("."):
            if not isinstance(cur, dict) or p not in cur:
                return default
            cur = cur[p]
        return cur


def _to_cfg(x):
    if isinstance(x, dict):
        return Cfg({k: _to_cfg(v) for k, v in x.items()})
    if isinstance(x, list):
        return [_to_cfg(v) for v in x]
    return x


def _merge(a, b):
    out = copy.deepcopy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and not v.get("_replace_", False):
            out[k] = _merge(out[k], v)
        else:
            if isinstance(v, dict):
                v = {kk: vv for kk, vv in v.items() if kk != "_replace_"}
            out[k] = copy.deepcopy(v)
    return out


def load_yaml_with_base(path):
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("_base_", None)
    if bases is None:
        return cfg
    if isinstance(bases, str):
        bases = [bases]
    merged = {}
    for b in bases:
        bp = b if os.path.isabs(b) else os.path.join(os.path.dirname(path), b)
        merged = _merge(merged, load_yaml_with_base(bp))
    return _merge(merged, cfg)


def _parse_value(s):
    try:
        return yaml.safe_load(s)
    except Exception:
        return s


def apply_overrides(cfg, overrides):
    for ov in overrides or []:
        if "=" not in ov:
            raise ValueError(f"override must look like key.sub=value, got {ov!r}")
        key, val = ov.split("=", 1)
        cur = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        cur[parts[-1]] = _parse_value(val)
    return cfg


def load_config(path, overrides=None):
    cfg = load_yaml_with_base(path)
    cfg = apply_overrides(cfg, overrides)
    cfg = _to_cfg(cfg)
    resolve_paths(cfg)
    return cfg


def resolve_paths(cfg):
    """Fill derived paths (splits/h5/text cache) from work_dir when left null."""
    p = cfg.paths
    wd = p.work_dir
    if not p.get("splits_dir"):
        p["splits_dir"] = os.path.join(wd, "splits")
    if not p.get("h5_dir"):
        p["h5_dir"] = os.path.join(wd, "h5")
    if not p.get("text_cache"):
        tag = "hilum_raw" if cfg.text.hilum_text == "hilum" else "v1"
        p["text_cache"] = os.path.join(wd, "text", f"cxrbert_general_{tag}.pt")
    if not p.get("image_index_csv"):
        p["image_index_csv"] = os.path.join(p["splits_dir"], "image_index.csv")
    return cfg


def base_argparser(desc):
    ap = argparse.ArgumentParser(description=desc)
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[], help="overrides key.sub=value")
    return ap


def dump_config(cfg, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(json.loads(json.dumps(cfg)), f, sort_keys=False)
