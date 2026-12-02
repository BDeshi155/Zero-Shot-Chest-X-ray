"""Zero-shot protocol guards (Section 2). Any violation raises -> the run stops.

R0  train-split unseen label columns dropped immediately on load
R1  no unseen class name/synonym in any TRAINING prompt
R2  no class-specific parameter (no tensor dim equal to #classes)
R3  val unseen columns never loaded; model selection on val-seen only
R5  test unseen labels read once per run (lock file)
R7  no CXR-BERT-specialized / CheXzero weights inside our model
"""
import datetime as _dt
import hashlib
import json
import os
import re

import pandas as pd

from .constants import (BLACKLIST_V1, SEEN_CLASSES, UNSEEN_CLASSES)


class ProtocolViolation(RuntimeError):
    pass


def _fail(msg):
    raise ProtocolViolation("[ZERO-SHOT PROTOCOL VIOLATION] " + msg)


# ----------------------------------------------------------------------------------------- R0/R3
def read_csv_guarded(path, allow_unseen=False, **kw):
    """Read a label CSV. Unless allow_unseen=True the 5 unseen columns are never parsed
    (they are excluded at the parser level via `usecols`). Only eval_test.py and the
    test-label writer in build_splits.py are allowed to pass allow_unseen=True
    (enforced by tests/test_protocol_static.py)."""
    if allow_unseen:
        return pd.read_csv(path, **kw)
    unseen = set(UNSEEN_CLASSES)
    if "usecols" in kw:
        bad = set(kw["usecols"]) & unseen
        if bad:
            _fail(f"attempt to read unseen columns {bad} from {path}")
        return pd.read_csv(path, **kw)
    return pd.read_csv(path, usecols=lambda c: c not in unseen, **kw)


def assert_no_unseen_columns(df, context):
    bad = [c for c in df.columns if c in set(UNSEEN_CLASSES)]
    if bad:
        _fail(f"{context}: unseen label columns present: {bad}")


# ----------------------------------------------------------------------------------------- R1
def find_blacklisted(text, blacklist=BLACKLIST_V1):
    t = text.lower()
    return [w for w in blacklist if w in t]


def assert_training_prompts_clean(prompts, blacklist=BLACKLIST_V1, hidden_prompts=None):
    """prompts: list[str] used for TRAINING. hidden_prompts: exact strings of proxy-hidden
    classes (proxy version of R1)."""
    for p in prompts:
        hits = find_blacklisted(p, blacklist)
        if hits:
            _fail(f"training prompt {p!r} contains blacklisted term(s) {hits}")
    if hidden_prompts:
        leak = set(prompts) & set(hidden_prompts)
        if leak:
            _fail(f"proxy-hidden prompts appear in training prompts: {sorted(leak)[:5]}")


def assert_train_classes_ok(train_classes, hidden=()):
    bad = set(train_classes) & (set(UNSEEN_CLASSES) | set(hidden))
    if bad:
        _fail(f"unseen/hidden classes in training class list: {bad}")
    if not set(train_classes) <= set(SEEN_CLASSES):
        _fail("training classes must be a subset of the 40 seen classes")


# ----------------------------------------------------------------------------------------- R2
def assert_no_class_specific_params(model, forbidden_sizes):
    forbidden = set(int(x) for x in forbidden_sizes)
    bad = []
    for name, t in list(model.named_parameters()) + list(model.named_buffers()):
        if any(int(d) in forbidden for d in t.shape):
            bad.append((name, tuple(t.shape)))
    if bad:
        _fail(f"tensors with a dimension in {sorted(forbidden)} (class-specific?): {bad[:10]}")


# ----------------------------------------------------------------------------------------- R7
def assert_text_model_allowed(name_or_path):
    s = str(name_or_path).lower()
    if "specialized" in s or "chexzero" in s:
        _fail(f"text model {name_or_path!r} is not allowed (R7)")
    if "cxr-bert-general" not in s and "cxr_bert_general" not in s and "cxrbert-general" not in s:
        _fail(f"text model {name_or_path!r} must be CXR-BERT-general (name must contain "
              f"'CXR-BERT-general'; if you mounted it locally keep that in the folder name)")


def assert_image_ckpt_allowed(path, state_dict_keys):
    s = str(path).lower()
    if "chexzero" in s:
        _fail(f"image checkpoint path {path!r} looks like CheXzero (R7)")
    keys = list(state_dict_keys)
    if any(k.startswith("visual.") or k.startswith("transformer.resblocks") for k in keys):
        _fail("image checkpoint contains CLIP/CheXzero-style keys (R7)")


# ----------------------------------------------------------------------------------------- R5
class TestLock:
    """One lock per evaluated run. Re-running requires --force and is logged."""

    def __init__(self, lock_dir, run_name):
        self.lock_dir = lock_dir
        safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", run_name)
        self.path = os.path.join(lock_dir, f"{safe}.lock")
        self.log_path = os.path.join(lock_dir, "test_access_log.jsonl")

    def check(self, force=False):
        if os.path.exists(self.path) and not force:
            with open(self.path) as f:
                info = f.read()
            _fail(f"test labels were already used for this run ({self.path}):\n{info}\n"
                  f"Re-evaluation needs --force (and will be logged).")

    def write(self, pred_file, extra=None):
        os.makedirs(self.lock_dir, exist_ok=True)
        h = sha256_file(pred_file) if pred_file and os.path.exists(pred_file) else None
        rec = {"time": _dt.datetime.now().isoformat(), "pred_file": pred_file, "pred_sha256": h,
               "rerun": os.path.exists(self.path)}
        rec.update(extra or {})
        with open(self.path, "w") as f:
            json.dump(rec, f, indent=2)
        with open(self.log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()
