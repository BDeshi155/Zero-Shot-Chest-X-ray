"""Numerical check: our DinoViT (+ strict ckpt load) == CheXFound repo implementation.
Needs a clone of RPIDIAL/CheXFound; pass its path via CHEXFOUND_REPO (default ../CheXFound)."""
import os, sys, tempfile
os.environ["XFORMERS_DISABLED"] = "1"
import torch, yaml
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
REPO = os.environ.get("CHEXFOUND_REPO", os.path.join(os.path.dirname(ROOT), "CheXFound"))
sys.path.insert(0, REPO)
from chexfound.models import vision_transformer as rv  # repo
from models.chexfound_vit import build_chexfound
from models.lora import inject_lora, lora_scale_ctx

def make_repo_ckpt(tmp, arch="vit_small", img=64, chunks=4, regs=4, ffn="swiglufused"):
    torch.manual_seed(0)
    m = rv.__dict__[arch](img_size=img, patch_size=16, init_values=1e-5, ffn_layer=ffn, block_chunks=chunks,
                          qkv_bias=True, proj_bias=True, ffn_bias=True, num_register_tokens=regs,
                          interpolate_offset=0.1, interpolate_antialias=False)
    with torch.no_grad():
        for p in m.parameters():
            p.normal_(0, 0.05)
        for n, p in m.named_parameters():
            if n.endswith("gamma"): p.uniform_(0.5, 1.5)
    m.eval()
    sd = {"backbone." + k: v for k, v in m.state_dict().items()}
    sd["dino_head.mlp.0.weight"] = torch.zeros(3, 3)
    ck = os.path.join(tmp, "teacher_checkpoint.pth"); torch.save({"teacher": sd}, ck)
    cf = os.path.join(tmp, "config.yaml")
    yaml.safe_dump({"student": {"arch": arch, "patch_size": 16, "ffn_layer": ffn, "block_chunks": chunks,
                                "num_register_tokens": regs, "layerscale": 1e-5, "qkv_bias": True,
                                "proj_bias": True, "ffn_bias": True, "interpolate_offset": 0.1,
                                "interpolate_antialias": False},
                    "crops": {"global_crops_size": img}}, open(cf, "w"))
    return m, cf, ck

def main():
    for ffn, chunks in [("swiglufused", 4), ("mlp", 0)]:
        with tempfile.TemporaryDirectory() as tmp:
            ref, cf, ck = make_repo_ckpt(tmp, ffn=ffn, chunks=chunks)
            ours, st = build_chexfound(cf, ck)
            ours.eval()
            for size in (64, 48, 80):
                x = torch.randn(2, 3, size, size)
                with torch.no_grad():
                    r = ref.forward_features(x)
                    c, p = ours(x)
                    # also compare against repo get_intermediate_layers (used by GLoRI eval)
                    gi = ref.get_intermediate_layers(x, n=1, return_class_token=True)[0]
                e1 = (r["x_norm_clstoken"] - c).abs().max().item()
                e2 = (r["x_norm_patchtokens"] - p).abs().max().item()
                e3 = (gi[0] - p).abs().max().item()
                print(f"ffn={ffn:11s} chunks={chunks} size={size}: max|cls diff|={e1:.2e} max|patch diff|={e2:.2e} "
                      f"(vs get_intermediate_layers {e3:.2e}) patches={p.shape[1]}")
                assert e1 < 1e-4 and e2 < 1e-4 and e3 < 1e-4
            # LoRA: zero-init B => identical; scale 0 => identical even after B is non-zero
            targets = {"qkv", "proj", "w12", "w3"} if ffn != "mlp" else {"qkv", "proj", "fc1", "fc2"}
            n = inject_lora(ours, range(ours.depth), targets, 4, 8, 0.0)
            assert n == ours.depth * 4, n
            x = torch.randn(2, 3, 64, 64)
            with torch.no_grad():
                c0, _ = ours(x)
                r = ref.forward_features(x)
                assert (c0 - r["x_norm_clstoken"]).abs().max() < 1e-4
                for mod in ours.modules():
                    if hasattr(mod, "lora_B"): mod.lora_B.normal_(0, 0.1)
                c1, _ = ours(x)
                with lora_scale_ctx(ours, 0.0):
                    c2, _ = ours(x)
            assert (c1 - c0).abs().max() > 1e-3, "LoRA has no effect!"
            assert (c2 - c0).abs().max() < 1e-4, "LoRA scale 0 must equal base model"
            print(f"  LoRA ({ffn}): wraps {n} linears, affects output, scale0 == base  ✓")
    print("VIT EQUIVALENCE OK")

if __name__ == "__main__":
    main()
