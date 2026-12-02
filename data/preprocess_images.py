"""Step 2: JPG -> grayscale -> aspect-preserving resize -> centred zero-pad square -> HDF5 per split.

Row order of the HDF5 == row order of {split}_frontal.csv (asserted: the HDF5 stores dicom_id too).
Writes {split}.h5 and {split}_index.csv (= {split}_frontal.csv + h5_row + ok) into paths.h5_dir.
Resumable: an interrupted split continues from the attribute `n_done`.

Run:  python -m data.preprocess_images --config configs/base.yaml [--splits train val test]
"""
import io
import os
import time
from multiprocessing import Pool

import h5py
import numpy as np
import pandas as pd
from PIL import Image

from common.config import base_argparser, load_config
from common.protocol import assert_no_unseen_columns, read_csv_guarded
from common.utils import get_logger, save_json
from models.chexfound_vit import read_chexfound_config

Image.MAX_IMAGE_PIXELS = None


def load_and_square(path, size):
    """Returns uint8 array (size, size). Aspect ratio preserved, centred zero padding."""
    with Image.open(path) as im:
        im.draft("L", (size, size))           # fast JPEG DCT-domain downscale (never below `size`)
        im = im.convert("L")
        w, h = im.size
        s = size / max(w, h)
        nw, nh = max(1, round(w * s)), max(1, round(h * s))
        im = im.resize((nw, nh), Image.BICUBIC, reducing_gap=3.0 if max(w, h) > 2 * size else None)
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(im, ((size - nw) // 2, (size - nh) // 2))
        return np.asarray(canvas, dtype=np.uint8), (w, h)


def encode(arr, storage, quality):
    if storage == "raw":
        return arr
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=quality, subsampling=0, optimize=False)
    return np.frombuffer(buf.getvalue(), dtype=np.uint8)


def decode(item, storage, size=None):
    if storage == "raw":
        return np.array(item, dtype=np.uint8)
    with Image.open(io.BytesIO(item.tobytes())) as im:
        return np.array(im.convert("L"), dtype=np.uint8)


def _work(args):
    i, path, size, storage, quality = args
    try:
        arr, orig = load_and_square(path, size)
        return i, encode(arr, storage, quality), None
    except Exception as e:  # noqa
        return i, None, f"{type(e).__name__}: {e}"


def process_split(split, cfg, size, log):
    src = os.path.join(cfg.paths.splits_dir, f"{split}_frontal.csv")
    df = read_csv_guarded(src)
    assert_no_unseen_columns(df, src)
    n = len(df)
    os.makedirs(cfg.paths.h5_dir, exist_ok=True)
    h5p = os.path.join(cfg.paths.h5_dir, f"{split}.h5")
    idxp = os.path.join(cfg.paths.h5_dir, f"{split}_index.csv")
    storage = cfg.preprocess.storage
    if os.path.exists(idxp) and os.path.exists(h5p):
        with h5py.File(h5p, "r") as f:
            if f.attrs.get("complete", False):
                log.info(f"[{split}] already complete -> skip")
                return
    mode = "a" if os.path.exists(h5p) else "w"
    with h5py.File(h5p, mode) as f:
        if "images" not in f:
            if storage == "raw":
                f.create_dataset("images", shape=(n, size, size), dtype=np.uint8, chunks=(1, size, size))
            else:
                f.create_dataset("images", shape=(n,), dtype=h5py.vlen_dtype(np.uint8))
            f.create_dataset("dicom_id", data=df["dicom_id"].astype(str).to_numpy().astype("S"))
            f.create_dataset("ok", shape=(n,), dtype=np.uint8)
            f.attrs.update({"size": size, "storage": storage, "n": n, "n_done": 0, "complete": False,
                            "resize": "aspect-preserving bicubic, centred zero pad, grayscale uint8"})
        else:
            assert f.attrs["n"] == n and f.attrs["size"] == size and f.attrs["storage"] == storage, \
                "existing HDF5 was created with different settings; delete it"
            ids = f["dicom_id"][:].astype(str)
            assert (ids == df["dicom_id"].astype(str).to_numpy()).all(), "row order changed; delete HDF5"
        start = int(f.attrs["n_done"])
        log.info(f"[{split}] {n:,} images, starting at {start:,} -> {h5p}")
        jobs = [(i, p, size, storage, cfg.preprocess.jpeg_quality)
                for i, p in enumerate(df["path"].tolist()) if i >= start]
        errors = []
        t0, done = time.time(), start
        chunk = cfg.preprocess.chunk
        with Pool(cfg.preprocess.num_workers) as pool:
            buf = []
            for i, data, err in pool.imap(_work, jobs, chunksize=16):
                buf.append((i, data, err))
                if len(buf) >= chunk:
                    done = _flush(f, buf, errors)
                    buf = []
                    if (done // chunk) % 40 == 0:
                        rate = (done - start) / max(time.time() - t0, 1e-6)
                        log.info(f"[{split}] {done:,}/{n:,}  {rate:.1f} img/s  "
                                 f"eta {(n - done) / max(rate, 1e-6) / 60:.1f} min")
            if buf:
                done = _flush(f, buf, errors)
        assert done == n
        ok = f["ok"][:]
        f.attrs["complete"] = True
    df["h5_row"] = np.arange(n)
    df["ok"] = ok
    df.to_csv(idxp, index=False)
    n_bad = int((ok == 0).sum())
    log.info(f"[{split}] done: ok={int(ok.sum()):,} failed={n_bad:,}")
    if errors:
        pd.DataFrame(errors, columns=["h5_row", "error"]).to_csv(
            os.path.join(cfg.paths.h5_dir, f"{split}_failed.csv"), index=False)
    # 14.3: row order check (full)
    with h5py.File(h5p, "r") as f:
        ids = f["dicom_id"][:].astype(str)
    assert (ids == df["dicom_id"].astype(str).to_numpy()).all(), "HDF5/CSV row order mismatch"
    log.info(f"[{split}] HDF5 row order == CSV row order  ✓")
    return {"n": n, "failed": n_bad}


def _flush(f, buf, errors):
    ds = f["images"]
    first, last = buf[0][0], buf[-1][0] + 1
    assert last - first == len(buf), "non-contiguous chunk"
    ok = np.zeros(len(buf), dtype=np.uint8)
    for j, (i, data, err) in enumerate(buf):
        if data is None:
            errors.append((i, err))
        else:
            ds[i] = data
            ok[j] = 1
    f["ok"][first:last] = ok
    f.attrs["n_done"] = last
    f.flush()
    return last


def main():
    ap = base_argparser("preprocess images to HDF5")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    args = ap.parse_args()
    cfg = load_config(args.config, args.opts)
    log = get_logger(log_file=os.path.join(cfg.paths.h5_dir, "preprocess.log"))
    size = cfg.preprocess.image_size or read_chexfound_config(cfg.paths.chexfound_config)["img_size"]
    log.info(f"target size = {size} (storage={cfg.preprocess.storage})")
    rep = {}
    for s in args.splits:
        rep[s] = process_split(s, cfg, int(size), log)
    save_json(rep, os.path.join(cfg.paths.h5_dir, f"preprocess_report_{'_'.join(args.splits)}.json"))


if __name__ == "__main__":
    main()
