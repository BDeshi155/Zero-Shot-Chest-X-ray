"""Step 3: frozen CXR-BERT-general -> last-4-layer hidden states for every prompt (45 x 6 x 2 = 540).

The encoder is frozen, so caching is exact (no quality change).  The cache ALSO contains the
unseen-class prompts: they are only ever used at inference.  Training code selects rows through
data.prompts.training_prompt_index(), which enforces R1.

Run (needs the HF model; internet on, or a local folder whose name contains CXR-BERT-general):
  python -m data.precompute_text --config configs/base.yaml
  python -m data.precompute_text --config configs/base.yaml --opts text.hilum_text=hilum   # ablation 6
"""
import os

import torch

from common.config import base_argparser, load_config
from common.constants import SEEN_CLASSES, UNSEEN_CLASSES
from common.protocol import assert_text_model_allowed
from common.utils import get_logger, load_json
from data.prompts import build_prompt_table


def find_sub(seq, sub):
    for s in range(len(seq) - len(sub) + 1):
        if seq[s:s + len(sub)] == sub:
            return s
    return -1


def load_text_model(name, log=None):
    from transformers import AutoModel, AutoTokenizer
    assert_text_model_allowed(name)
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModel.from_pretrained(name)          # BertModel (MLM head dropped)
    assert_text_model_allowed(getattr(model.config, "_name_or_path", name) or name)
    model.eval()
    ids_a = tok("Pleural Effusion", add_special_tokens=False)["input_ids"]
    ids_b = tok("pleural effusion", add_special_tokens=False)["input_ids"]
    assert ids_a == ids_b, "tokenizer is expected to lower-case (CXR-BERT: do_lower_case=True)"
    if log:
        log.info(f"text model {name}: {type(model).__name__}, hidden={model.config.hidden_size}, "
                 f"layers={model.config.num_hidden_layers}")
    return tok, model


def tokenize_rows(tok, rows, max_length):
    texts = [r["text"] for r in rows]
    raw = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    too_long = [(t, len(r)) for t, r in zip(texts, raw) if len(r) > max_length]
    assert not too_long, f"prompts longer than max_length={max_length}: {too_long[:3]}"
    enc = tok(texts, max_length=max_length, padding="max_length", truncation=True, return_tensors="pt")
    ids = enc["input_ids"]
    am = enc["attention_mask"].bool()
    special = (ids == tok.cls_token_id) | (ids == tok.sep_token_id)
    name_mask = torch.zeros_like(am)
    for k, r in enumerate(rows):
        if r["name_text"] is None:                      # Normal: all content tokens
            name_mask[k] = am[k] & ~special[k]
            continue
        sub = tok(r["name_text"], add_special_tokens=False)["input_ids"]
        seq = ids[k][am[k]].tolist()
        s = find_sub(seq, sub)
        assert s >= 0, f"class-name tokens not found in prompt {r['text']!r}"
        name_mask[k, s:s + len(sub)] = True
    return ids, am, special, name_mask


@torch.no_grad()
def encode_hidden(model, ids, am, n_layers, bs=64, device="cpu"):
    model = model.to(device)
    outs = []
    for s in range(0, len(ids), bs):
        o = model(input_ids=ids[s:s + bs].to(device), attention_mask=am[s:s + bs].long().to(device),
                  output_hidden_states=True)
        hs = torch.stack(o.hidden_states[-n_layers:], dim=1)       # [b, L, T, H]
        outs.append(hs.float().cpu())
    return torch.cat(outs)


def main():
    ap = base_argparser("precompute CXR-BERT-general prompt features")
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    out = cfg.paths.text_cache
    os.makedirs(os.path.dirname(out), exist_ok=True)
    log = get_logger(log_file=os.path.join(os.path.dirname(out), "precompute_text.log"))
    stats_p = os.path.join(cfg.paths.splits_dir, "class_stats.json")
    classes = load_json(stats_p)["class_order_csv"] if os.path.exists(stats_p) else SEEN_CLASSES + UNSEEN_CLASSES
    rows = build_prompt_table(classes, cfg.text.hilum_text)
    log.info(f"{len(rows)} prompts ({len(classes)} classes x 6 pairs x 2); hilum -> {cfg.text.hilum_text!r}")
    for r in rows[:4] + [r for r in rows if r["class_name"] in ("Hilum", "Normal")][:4]:
        log.info(f"   e.g. {r['text']}")
    tok, model = load_text_model(cfg.text.model_name, log)
    ids, am, special, name_mask = tokenize_rows(tok, rows, cfg.text.max_length)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    hidden = encode_hidden(model, ids, am, cfg.text.n_layers, device=dev)
    # determinism check: re-encode a few prompts, must be bit-identical up to float noise
    h2 = encode_hidden(model, ids[:8], am[:8], cfg.text.n_layers, device=dev)
    assert torch.allclose(hidden[:8], h2, atol=1e-5), "text encoder is not deterministic (eval mode?)"
    torch.save({
        "meta": {"model_name": cfg.text.model_name, "max_length": cfg.text.max_length,
                 "n_layers": cfg.text.n_layers, "hidden_size": int(model.config.hidden_size),
                 "hilum_text": cfg.text.hilum_text, "shape": list(hidden.shape)},
        "rows": rows, "classes": classes,
        "input_ids": ids, "attention_mask": am, "special_mask": special, "name_mask": name_mask,
        "hidden": hidden,
    }, out)
    log.info(f"saved {tuple(hidden.shape)} -> {out}  (max real length {int(am.sum(1).max())} tokens)")


if __name__ == "__main__":
    main()
