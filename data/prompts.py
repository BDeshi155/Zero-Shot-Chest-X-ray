"""Prompt construction (Section 3) and the TextBank that serves (pre-computed) text features.

Prompt table order:  for class c (labels.csv order) -> for template pair i (0..5) -> (pos, neg)
"""
import torch

from common.constants import NORMAL_PAIRS, N_TEMPLATES, TEMPLATE_PAIRS, class_text
from common.protocol import assert_training_prompts_clean, assert_train_classes_ok


def render(cls_name, pair, polarity, hilum_text="hilar enlargement"):
    """polarity 1 = positive template, 0 = negative template."""
    if cls_name == "Normal":
        return NORMAL_PAIRS[pair][0 if polarity == 1 else 1]
    tpl = TEMPLATE_PAIRS[pair][0 if polarity == 1 else 1]
    txt = tpl.format(class_text(cls_name, hilum_text))
    return txt[0].upper() + txt[1:]


def build_prompt_table(classes, hilum_text="hilar enlargement"):
    rows = []
    for ci, c in enumerate(classes):
        for i in range(N_TEMPLATES):
            for pol in (1, 0):
                rows.append({
                    "class_name": c, "class_idx": ci, "pair": i, "polarity": pol,
                    "text": render(c, i, pol, hilum_text),
                    "name_text": None if c == "Normal" else class_text(c, hilum_text),
                })
    return rows


class TextBank:
    """Holds tokenised prompts and (unless online mode) frozen CXR-BERT hidden states.

    hidden:      [P, L, T, H] float  (last L=4 layers), None in online mode
    attn_mask:   [P, T] bool   (non padding)
    name_mask:   [P, T] bool   (tokens of the class name; all content tokens for Normal)
    special:     [P, T] bool   ([CLS]/[SEP])
    input_ids:   [P, T] long
    """

    def __init__(self, path, trim=True, keep_hidden=True):
        d = torch.load(path, map_location="cpu", weights_only=False)
        self.meta = d["meta"]
        self.rows = d["rows"]
        self.classes = d["classes"]
        am = d["attention_mask"].bool()
        T = int(am.sum(1).max()) if trim else am.shape[1]
        self.attn_mask = am[:, :T].contiguous()
        self.name_mask = d["name_mask"].bool()[:, :T].contiguous()
        self.special = d["special_mask"].bool()[:, :T].contiguous()
        self.input_ids = d["input_ids"][:, :T].contiguous()
        self.hidden = d["hidden"][:, :, :T].float().contiguous() if (keep_hidden and d.get("hidden") is not None) else None
        self.hidden_dim = int(d["meta"]["hidden_size"])
        self.n_layers = int(d["meta"]["n_layers"])
        self._lookup = {(r["class_name"], r["pair"], r["polarity"]): k for k, r in enumerate(self.rows)}
        self.T = T

    def __len__(self):
        return len(self.rows)

    def index(self, classes, pairs):
        """LongTensor [C, K, 2] of prompt rows; [..., 0] = positive, [..., 1] = negative."""
        out = torch.empty(len(classes), len(pairs), 2, dtype=torch.long)
        for ci, c in enumerate(classes):
            for ki, p in enumerate(pairs):
                out[ci, ki, 0] = self._lookup[(c, p, 1)]
                out[ci, ki, 1] = self._lookup[(c, p, 0)]
        return out

    def texts(self, idx):
        return [self.rows[int(i)]["text"] for i in idx.reshape(-1)]

    def gather(self, idx, device=None):
        """Returns a dict of tensors for the flat prompt rows `idx` (1-D)."""
        idx = idx.reshape(-1)
        out = {"attn_mask": self.attn_mask[idx], "name_mask": self.name_mask[idx],
               "special": self.special[idx], "input_ids": self.input_ids[idx]}
        if self.hidden is not None:
            out["hidden"] = self.hidden[idx]
        if device is not None:
            out = {k: v.to(device, non_blocking=True) for k, v in out.items()}
        return out


def training_prompt_index(bank, train_classes, pairs, hidden_classes=()):
    """Builds the [C, K, 2] index used in the training loop and runs the R1 checks on the
    exact strings that will be fed to the model."""
    assert_train_classes_ok(train_classes, hidden_classes)
    idx = bank.index(train_classes, pairs)
    train_texts = bank.texts(idx)
    hidden_texts = []
    if hidden_classes:
        hidden_texts = bank.texts(bank.index(list(hidden_classes), list(range(N_TEMPLATES))))
    assert_training_prompts_clean(train_texts, hidden_prompts=hidden_texts)
    return idx
