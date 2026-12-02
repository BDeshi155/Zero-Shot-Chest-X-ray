"""HDF5-backed datasets + augmentation (Section 1.6) + a resumable/distributed sampler."""
import math
import os
import random

import h5py
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import InterpolationMode, RandomResizedCrop

from common.protocol import assert_no_unseen_columns, read_csv_guarded
from data.preprocess_images import decode


def minmax(x, eps=1e-6):
    lo, hi = x.amin(), x.amax()
    return (x - lo) / (hi - lo + eps) if float(hi - lo) > eps else x * 0.0


class TrainAugment:
    """RandomResizedCrop(0.85-1, 0.95-1.05) -> rotate ±10° -> [min-max] -> brightness/contrast ±0.1.

    Order matters: brightness/contrast are LINEAR, so they must come after the per-image min-max
    rescale (otherwise min-max would undo them). No horizontal flip (heart side is meaningful)."""

    def __init__(self, out_size, aug_cfg, do_minmax=True):
        self.size = [out_size, out_size]
        self.scale = tuple(aug_cfg.rrc_scale)
        self.ratio = tuple(aug_cfg.rrc_ratio)
        self.rot = float(aug_cfg.rotation_deg)
        self.b = float(aug_cfg.brightness)
        self.c = float(aug_cfg.contrast)
        self.do_minmax = do_minmax
        assert not aug_cfg.get("hflip", False), "horizontal flip is forbidden (spec 1.6)"

    def __call__(self, x):  # x: [1,H,W] float in [0,1]
        i, j, h, w = RandomResizedCrop.get_params(x, self.scale, self.ratio)
        x = TF.resized_crop(x, i, j, h, w, self.size, InterpolationMode.BICUBIC, antialias=True)
        if self.rot > 0:
            ang = float(torch.empty(1).uniform_(-self.rot, self.rot))
            x = TF.rotate(x, ang, interpolation=InterpolationMode.BILINEAR, fill=[0.0])
        x = x.clamp_(0, 1)
        if self.do_minmax:
            x = minmax(x)
        if self.b > 0:
            x = x * float(torch.empty(1).uniform_(1 - self.b, 1 + self.b))
        if self.c > 0:
            m = x.mean()
            x = (x - m) * float(torch.empty(1).uniform_(1 - self.c, 1 + self.c)) + m
        return x.clamp_(0, 1)


class EvalTransform:
    def __init__(self, out_size, do_minmax=True):
        self.size = out_size
        self.do_minmax = do_minmax

    def __call__(self, x):
        if x.shape[-1] != self.size or x.shape[-2] != self.size:
            x = TF.resize(x, [self.size, self.size], InterpolationMode.BICUBIC, antialias=True).clamp_(0, 1)
        return minmax(x) if self.do_minmax else x


def patient_subset(df, frac=None, max_samples=None, seed=0):
    """Deterministic subset by subject_id (keeps all images of a chosen patient)."""
    if not frac and not max_samples:
        return df
    subj = np.array(sorted(df["subject_id"].unique()))
    rng = np.random.RandomState(seed)
    rng.shuffle(subj)
    if frac:
        subj = subj[: max(1, int(round(len(subj) * frac)))]
        out = df[df["subject_id"].isin(set(subj))]
    else:
        counts = df.groupby("subject_id").size().reindex(subj).to_numpy()
        k = int(np.searchsorted(np.cumsum(counts), max_samples, side="right"))
        out = df[df["subject_id"].isin(set(subj[: max(1, k)]))]
    return out.reset_index(drop=True)


class H5Dataset(Dataset):
    def __init__(self, index_csv, h5_path, label_cols=None, transform=None, subsample_frac=None,
                 max_samples=None, seed=0, rows=None):
        df = read_csv_guarded(index_csv)
        assert_no_unseen_columns(df, index_csv)
        n_all = len(df)
        df = df[df["ok"] == 1].reset_index(drop=True)
        self.n_failed = n_all - len(df)
        df = patient_subset(df, subsample_frac, max_samples, seed)
        if rows is not None:
            df = df.iloc[rows].reset_index(drop=True)
        self.df = df
        self.h5_path = h5_path
        self.h5_rows = df["h5_row"].to_numpy()
        self.label_cols = list(label_cols) if label_cols is not None else None
        if self.label_cols:
            missing = [c for c in self.label_cols if c not in df.columns]
            assert not missing, f"label columns missing in {index_csv}: {missing}"
            y = df[self.label_cols].to_numpy(dtype=np.float32)
            assert set(np.unique(y)) <= {0.0, 1.0}
            self.labels = torch.from_numpy(y)
        else:
            self.labels = None
        self.transform = transform
        with h5py.File(h5_path, "r") as f:
            self.storage = f.attrs["storage"]
            self.size = int(f.attrs["size"])
            assert bool(f.attrs.get("complete", False)), f"{h5_path} is incomplete; rerun preprocessing"
            ids = f["dicom_id"][:].astype(str)
        assert (ids[self.h5_rows] == df["dicom_id"].astype(str).to_numpy()).all(), \
            f"HDF5 {h5_path} and {index_csv} disagree on row order"
        self._f = None
        self._pid = None

    def __len__(self):
        return len(self.df)

    def _ds(self):
        if self._f is None or self._pid != os.getpid():
            self._f = h5py.File(self.h5_path, "r")
            self._pid = os.getpid()
        return self._f["images"]

    def load_uint8(self, i):
        return decode(self._ds()[int(self.h5_rows[i])], self.storage)

    def __getitem__(self, i):
        arr = self.load_uint8(i)
        x = torch.from_numpy(np.ascontiguousarray(arr)).float().div_(255.0).unsqueeze(0)
        if self.transform is not None:
            x = self.transform(x)
        y = self.labels[i] if self.labels is not None else torch.zeros(0)
        return x.to(torch.float16), y, i

    def __getstate__(self):  # h5py handles are not picklable -> reopen in workers
        s = self.__dict__.copy()
        s["_f"] = None
        s["_pid"] = None
        return s


class ResumableSampler(Sampler):
    """Deterministic per-epoch permutation, sharded over ranks, can start mid-epoch."""

    def __init__(self, n, shuffle=True, seed=0, rank=0, world=1):
        self.n, self.shuffle, self.seed, self.rank, self.world = n, shuffle, seed, rank, world
        self.per_rank = n // world
        self.epoch, self.start = 0, 0

    def set_epoch(self, epoch, start=0):
        self.epoch, self.start = epoch, start

    def _indices(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.seed * 1_000_003 + self.epoch)
            perm = torch.randperm(self.n, generator=g)
        else:
            perm = torch.arange(self.n)
        return perm[self.rank::self.world][: self.per_rank]

    def __iter__(self):
        return iter(self._indices()[self.start:].tolist())

    def __len__(self):
        return self.per_rank - self.start


def worker_init_fn(worker_id):
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def contiguous_shard(n, rank, world):
    per = math.ceil(n / world)
    return list(range(rank * per, min(n, (rank + 1) * per)))
