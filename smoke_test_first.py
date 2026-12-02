"""Run this FIRST, in a free Kaggle CPU session. ~2 minutes. It checks the two things the
author could NOT verify from their sandbox (no Kaggle / no HuggingFace access), and that
everything downstream depends on.  If both pass, the rest of the pipeline is worth starting.

    cd /kaggle/working/zsxr && python smoke_test_first.py --config configs/kaggle_t4x2_fast.yaml
"""
import sys, argparse, torch
sys.path.insert(0, ".")
from common.config import load_config

_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default="configs/kaggle_t4x2_fast.yaml")
_ap.add_argument("--opts", nargs="*", default=[])
_a = _ap.parse_args()
cfg = load_config(_a.config, _a.opts)

# ---------------------------------------------------------------- 1. real CheXFound ViT-L
print("=" * 70, "\n1. CheXFound checkpoint -> our ViT\n", "=" * 70)
from models.chexfound_vit import build_chexfound, read_chexfound_config
st = read_chexfound_config(cfg.paths.chexfound_config)
print("   config.yaml ->", {k: v for k, v in st.items() if k != "used_defaults"})
print("   keys taken from ssl_default_config (NOT in your config.yaml):", st["used_defaults"])
m, st = build_chexfound(cfg.paths.chexfound_config, cfg.paths.chexfound_ckpt)
print(f"   loaded strictly: {sum(p.numel() for p in m.parameters())/1e6:.1f}M params, "
      f"depth={m.depth} dim={m.embed_dim} registers={m.num_register_tokens}")
ffn = type(m.blocks[0].mlp).__name__
print(f"   FFN type = {ffn}  ({'OK, LoRA targets w12/w3' if ffn == 'SwiGLUFFN' else '*** set lora.targets=[qkv,proj,fc1,fc2] ***'})")
for res in sorted({st["img_size"], int(cfg.image_encoder.get("image_size") or st["img_size"])}):
    with torch.no_grad():
        cls, P = m(torch.randn(1, 3, res, res))
    print(f"   forward @{res}px -> cls {tuple(cls.shape)}  patches {tuple(P.shape)}  "
          f"finite={bool(torch.isfinite(cls).all())}")

# ---------------------------------------------------------------- 2. CXR-BERT-general
print("=" * 70, "\n2. CXR-BERT-general (needs internet ON)\n", "=" * 70)
from data.precompute_text import load_text_model, tokenize_rows
from data.prompts import build_prompt_table
tok, bert = load_text_model(cfg.text.model_name)
rows = build_prompt_table(["Cardiomegaly", "Normal", "Hilum", "Round(ed) Atelectasis"], cfg.text.hilum_text)
ids, am, special, name_mask = tokenize_rows(tok, rows, cfg.text.max_length)
print(f"   {len(rows)} prompts tokenised, longest = {int(am.sum(1).max())} tokens (max_length {cfg.text.max_length})")
for k in (0, 1, 12, 13, 24, 25):
    print(f"   {rows[k]['text']!r:55s} name_tokens={int(name_mask[k].sum())}")

# ---------------------------------------------------------------- 3. how different are the prompts?
with torch.no_grad():
    h = bert(input_ids=ids, attention_mask=am.long()).last_hidden_state[:, 0]
h = torch.nn.functional.normalize(h, dim=-1)
sim = h @ h.t()
off = sim[~torch.eye(len(h), dtype=bool)]
print(f"\n   [CLS] cosine between prompts: mean {off.mean():.3f}  min {off.min():.3f}  max {off.max():.3f}")
print("   (near 1.0 is expected for a raw MLM encoder -- that is exactly why the spec uses")
print("    token-level features + a trainable adapter instead of the CLS vector.)")
print("\nBOTH CHECKS PASSED -> go on to build_splits.")
