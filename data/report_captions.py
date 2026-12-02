"""Report-caption supervision (v1.5): clean, unseen-free report sentences per TRAIN study.

Input: the caption pipeline's `s5_clean/study_sentences.parquet` (one row per train study, sentences
joined by newlines). Every sentence there already passed the unseen lexicon + LLM detector + R1 guard.

Protocol guards (fail loudly, like the rest of zsxr):
  * captions may only belong to TRAIN studies: any val/test study id -> ProtocolViolation
  * R1 again, on the exact strings fed to the model: BLACKLIST_V1 as substring + BLACKLIST_EXTENDED at a
    word start. Offending sentences are dropped and logged; if more than max_drop_frac of the unique
    sentences hit, the caption file is considered wrong and training stops.

Sampling: for each image of a batch one sentence of its study is drawn. The target matrix is
multi-positive: M[a, b] = 1 if the sentence drawn for image b also occurs in image a's study
("No pneumothorax." is a correct caption for thousands of studies, so it must not be a negative).
"""
import os
import re

import numpy as np
import pandas as pd
import torch

from common.constants import BLACKLIST_EXTENDED, BLACKLIST_V1
from common.protocol import ProtocolViolation

_EXT_RX = re.compile(r"\b(?:" + "|".join(re.escape(w) for w in BLACKLIST_EXTENDED) + ")", re.I)


def id_num(x):
    """'s50414267' / 'p10' / 50414267 / '50414267.0' -> 50414267"""
    s = str(x).strip()
    if s[:1] in ("s", "p", "S", "P"):
        s = s[1:]
    return int(float(s))


def r1_hits(text):
    t = text.lower()
    return [w for w in BLACKLIST_V1 if w in t] + [m.lower() for m in _EXT_RX.findall(t)]


class ReportCaptions:
    def __init__(self, path, forbidden_studies, log=None, max_drop_frac=0.01, dump_dir=None, extra_rx=None):
        """extra_rx: v6 proxy runs -- compiled regex of the proxy-hidden class words; matching sentences are
        treated exactly like R1 hits (dropped, and too many of them = wrong caption file)."""
        if not os.path.exists(path):
            raise FileNotFoundError(f"report captions not found: {path}")
        df = pd.read_parquet(path, columns=["study_id", "sentences"])
        df["study_id"] = df["study_id"].map(id_num)
        assert df["study_id"].is_unique, "study_sentences.parquet must have one row per study"
        leak = sorted(set(df["study_id"]) & set(forbidden_studies))
        if leak:
            raise ProtocolViolation(f"[ZERO-SHOT PROTOCOL VIOLATION] {len(leak)} caption studies belong to "
                                    f"val/test (e.g. {leak[:3]}): captions must come from TRAIN reports only")

        text_id, texts, per_study, dropped = {}, [], {}, {}
        for st, blob in zip(df["study_id"].to_numpy(), df["sentences"].to_numpy()):
            ids = []
            for s in str(blob).split("\n"):
                s = s.strip()
                if not s:
                    continue
                if s not in text_id:
                    hits = r1_hits(s)
                    if not hits and extra_rx is not None:
                        hits = [m.lower() for m in extra_rx.findall(s)]
                    if hits:
                        dropped[s] = hits
                        text_id[s] = -1
                        continue
                    text_id[s] = len(texts)
                    texts.append(s)
                k = text_id[s]
                if k >= 0 and k not in ids:
                    ids.append(k)
            if ids:
                per_study[int(st)] = np.asarray(ids, dtype=np.int64)
        n_unique = len(texts) + len(dropped)
        if dump_dir and dropped:
            os.makedirs(dump_dir, exist_ok=True)
            pd.DataFrame({"text": list(dropped), "r1_hits": [";".join(v) for v in dropped.values()]}) \
                .to_csv(os.path.join(dump_dir, "report_r1_dropped.csv"), index=False)
        if len(dropped) > max_drop_frac * max(n_unique, 1):
            raise ProtocolViolation(f"[ZERO-SHOT PROTOCOL VIOLATION] {len(dropped)}/{n_unique} unique caption "
                                    f"sentences contain unseen terms (e.g. {list(dropped)[:3]}): wrong caption file?")
        self.texts = texts
        self.per_study = per_study
        self.n_dropped_r1 = len(dropped)
        if log:
            log.info(f"report captions: {len(per_study):,} studies, {len(texts):,} unique sentences "
                     f"(R1 check dropped {len(dropped)}) <- {path}")

    # study ids arrive as 's53781756' (Kaggle splits) or 53781756 (ints): always compare via id_num
    def coverage(self, study_ids):
        s = np.asarray(study_ids)
        return float(np.mean([id_num(x) in self.per_study for x in s])) if len(s) else 0.0

    def sample(self, study_ids, rng):
        """study_ids: array [B]. Returns texts [B], M [B, B] float (multi-positive), valid [B] bool."""
        B = len(study_ids)
        sets, pick, valid = [], np.full(B, -1, dtype=np.int64), np.zeros(B, dtype=bool)
        for i, st in enumerate(study_ids):
            ids = self.per_study.get(id_num(st))
            sets.append(ids)
            if ids is not None:
                pick[i] = ids[rng.integers(len(ids))]
                valid[i] = True
        M = np.zeros((B, B), dtype=np.float32)
        for a in range(B):
            if sets[a] is not None:
                M[a] = np.isin(pick, sets[a]) & valid
        texts = [self.texts[k] if k >= 0 else "" for k in pick]
        return texts, torch.from_numpy(M), torch.from_numpy(valid)


class FrozenSentenceEncoder:
    """Frozen CXR-BERT-general run online for the sampled sentences (no gradients). Produces exactly the
    same features as the cached prompt bank (last n_layers hidden states, fp32, eval mode), so prompts
    and report sentences go through ONE shared, trainable text adapter."""

    def __init__(self, model_name, n_layers, max_length, device, log=None):
        from data.precompute_text import load_text_model
        self.tok, self.model = load_text_model(model_name, log)
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n_layers, self.max_length, self.device = int(n_layers), int(max_length), device

    @torch.no_grad()
    def __call__(self, texts):
        enc = self.tok(texts, max_length=self.max_length, padding="longest", truncation=True, return_tensors="pt")
        ids = enc["input_ids"].to(self.device)
        am = enc["attention_mask"].to(self.device).bool()
        with torch.autocast(device_type=self.device.type, enabled=False):
            o = self.model(input_ids=ids, attention_mask=am.long(), output_hidden_states=True)
        hidden = torch.stack(o.hidden_states[-self.n_layers:], dim=1).float()       # [B, L, T, H]
        special = (ids == self.tok.cls_token_id) | (ids == self.tok.sep_token_id)
        return {"hidden": hidden, "attn_mask": am, "special": special, "name_mask": am & ~special,
                "input_ids": ids}


def siglip_loss(logits, M, valid):
    """Sigmoid pairwise loss (SigLIP) with multi-positive targets, over the valid x valid block.
    Mean over valid PAIRS (not SigLIP's per-row sum), so its size does not grow with the batch and is
    comparable to the per-element classification loss -> report.w_* weights are interpretable.
    Rows/cols without a caption contribute 0 but stay in the graph (DDP needs every parameter to
    receive a gradient on every rank)."""
    M, valid = M.to(logits.device), valid.to(logits.device)
    z = 2.0 * M - 1.0
    m = (valid[:, None] & valid[None, :]).float()
    l = torch.nn.functional.softplus(-z * logits.float())      # = -log sigmoid(z * logit)
    return (l * m).sum() / m.sum().clamp(min=1.0)
