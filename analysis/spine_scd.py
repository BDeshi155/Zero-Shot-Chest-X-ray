"""v6.1: label-free spine measurement for Scoliosis (knowledge-guided, training-free, no label read).

Scoliosis is a lateral curvature of the spine, visible on FRONTAL radiographs. CXAS (Seibold et al., anatomy
segmentation of 159 structures incl. vertebrae T1-L5, trained on CT projections, no disease labels) segments
the vertebrae; the published CXAS feature "Spine-Center Distance" (SCD) is the mean distance of the vertebra
centres from the straight line regressed through them. A curved spine -> large SCD. We use it unchanged:

  SCD = mean_v |x_v - (a*y_v + b)| / sqrt(1 + a^2),  (x_v, y_v) = centre of vertebra v in the 512x512 mask,
  line fitted by least squares on all detected vertebrae; < MIN_VERT vertebrae -> NaN (no evidence).

Only frontal images are processed; lateral/other images receive their study's value later
(analysis.scoring scd_merge). Nothing here is tuned: model, threshold (0.5) and formula are CXAS defaults.

  python -m analysis.spine_scd --config C --opts ... --split test --weights <UNet_ResNet50_default.pth> --out P

Dependency note: only `cxas` (installed with --no-deps), `colorcet` and `gdown` are needed; cxas's package
__init__ (DICOM, SimpleITK, ...) is bypassed so the Kaggle numpy/pydicom versions stay untouched.
"""
import argparse
import importlib.util
import os
import sys
import time
import types

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from common.config import load_config
from common.protocol import read_csv_guarded

MIN_VERT = 6
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def import_cxas():
    """Import the CXAS model + label map without running cxas/__init__.py."""
    if "cxas" not in sys.modules or not hasattr(sys.modules["cxas"], "__path__"):
        spec = importlib.util.find_spec("cxas")
        assert spec is not None, "pip install --no-deps cxas colorcet gdown"
        pkg = types.ModuleType("cxas")
        pkg.__path__ = list(spec.submodule_search_locations)
        sys.modules["cxas"] = pkg
    from cxas.label_mapper import id2label_dict, label_mapper
    from cxas.models.UNet.backbone_unet import BackboneUNet
    vert = sorted({i for ids in label_mapper["all vertebrae"] for i in ids})
    return BackboneUNet, len(id2label_dict), vert


def load_cxas(weights, device):
    BackboneUNet, n_cls, vert = import_cxas()
    model = BackboneUNet("UNet_ResNet50_default", n_cls)
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [m for m in missing if "num_batches_tracked" not in m]
    assert len(real_missing) < 0.05 * len(model.state_dict()), f"CXAS weights do not fit: missing {real_missing[:5]}"
    return model.to(device).eval(), vert


class FrontalImages(Dataset):
    """Original JPG (as CXAS was trained: RGB, [0,1], ImageNet norm, plain resize to 512); HDF5 copy if the
    JPG is not mounted."""

    def __init__(self, df, h5_path):
        self.df = df.reset_index(drop=True)
        self.h5_path, self._ds = h5_path, None

    def __len__(self):
        return len(self.df)

    def _h5(self, i):
        import h5py
        from data.preprocess_images import decode
        if self._ds is None:
            f = h5py.File(self.h5_path, "r")
            self._ds, self._storage = f["images"], f.attrs["storage"]
        return decode(self._ds[int(self.df.loc[i, "h5_row"])], self._storage)

    def __getitem__(self, i):
        from PIL import Image
        p = str(self.df.loc[i, "path"]) if "path" in self.df.columns else ""
        src = "jpg"
        try:
            arr = np.asarray(Image.open(p).convert("L"))
        except Exception:
            arr, src = self._h5(i), "h5"
        x = torch.from_numpy(np.array(arr, dtype=np.uint8, copy=True)).float().div_(255.0)[None].expand(3, -1, -1)
        x = F.interpolate(x[None], size=(512, 512), mode="bilinear", align_corners=False)[0]
        return (x - MEAN) / STD, i, src == "h5"


def scd_from_masks(m):
    """m: bool [B, V, 512, 512] vertebra masks -> (scd [B], n_vert [B])."""
    B, V = m.shape[:2]
    area = m.sum((2, 3)).float()                                        # [B, V]
    ys = torch.arange(m.shape[2], device=m.device).float().view(1, 1, -1, 1)
    xs = torch.arange(m.shape[3], device=m.device).float().view(1, 1, 1, -1)
    cy = (m * ys).sum((2, 3)) / area.clamp(min=1)
    cx = (m * xs).sum((2, 3)) / area.clamp(min=1)
    ok = area > 0
    out, nv = np.full(B, np.nan), ok.sum(1).cpu().numpy()
    for b in range(B):
        if nv[b] < MIN_VERT:
            continue
        y, x = cy[b, ok[b]].cpu().numpy(), cx[b, ok[b]].cpu().numpy()
        a, c = np.polyfit(y, x, 1)
        out[b] = float(np.mean(np.abs(x - (a * y + c))) / np.sqrt(1 + a * a))
    return out, nv


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--opts", nargs="*", default=[])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="smoke test on the first N frontal images")
    a = ap.parse_args()
    cfg = load_config(a.config, a.opts)
    idx = read_csv_guarded(os.path.join(cfg.paths.h5_dir, f"{a.split}_index.csv"))
    idx = idx[idx["ok"] == 1]
    fr = idx[idx["frontal_rule"] > 0] if "frontal_rule" in idx.columns else idx
    if a.limit:
        fr = fr.head(a.limit)
    if "path" not in fr.columns:
        sp = read_csv_guarded(os.path.join(cfg.paths.splits_dir, f"{a.split}_frontal.csv"), usecols=["dicom_id", "path"])
        fr = fr.merge(sp, on="dicom_id", how="left")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, vert = load_cxas(a.weights, device)
    ds = FrontalImages(fr, os.path.join(cfg.paths.h5_dir, f"{a.split}.h5"))
    dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, shuffle=False, pin_memory=device.type == "cuda")
    scd, nv, used_h5 = np.full(len(ds), np.nan), np.zeros(len(ds), int), np.zeros(len(ds), bool)
    t0 = time.time()
    for k, (x, i, h5) in enumerate(dl):
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model._forward(x.to(device, non_blocking=True))["logits"][:, vert]
        s, n = scd_from_masks(logits.float().sigmoid() > 0.5)
        scd[i.numpy()], nv[i.numpy()], used_h5[i.numpy()] = s, n, h5.numpy()
        if (k + 1) % 200 == 0:
            done = (k + 1) * a.batch
            print(f"  {done:,}/{len(ds):,} ({done / (time.time() - t0):.1f} img/s)", flush=True)
    out = pd.DataFrame({"dicom_id": fr["dicom_id"].astype(str).to_numpy(), "study_id": fr["study_id"].to_numpy(),
                        "scd": scd, "n_vertebrae": nv, "from_h5": used_h5})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"wrote {a.out}: {len(out):,} frontal images | SCD valid {np.isfinite(scd).mean():.1%} | "
          f"median vertebrae {np.median(nv):.0f} | read from HDF5 (JPG missing) {used_h5.mean():.1%} | "
          f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
