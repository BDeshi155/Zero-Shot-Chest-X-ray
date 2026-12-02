"""AP / AUROC (sklearn-equivalent, tie-aware, sample-weighted) + patient-level bootstrap.

A patient-level bootstrap replicate = draw subjects with replacement; every image of a drawn
subject gets weight = number of times its subject was drawn.  AP/AUROC with integer weights is
identical to computing them on the physically resampled data, so we sort each class once and
evaluate 1000 replicates with vectorised cumulative sums.  tests/test_metrics.py checks equality
with sklearn (with and without weights).
"""
import numpy as np


def _prep(y, s):
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    ends = np.r_[np.nonzero(np.diff(s_sorted))[0], len(s) - 1]   # last index of each distinct score
    return order, y[order].astype(np.float64), ends


def _ap_auc_from_sorted(y_sorted, ends, W):
    """W: [R, n] weights already in sorted order. Returns ap [R], auc [R] (nan if undefined)."""
    tp = np.cumsum(W * y_sorted, axis=1)[:, ends]
    fp = np.cumsum(W * (1.0 - y_sorted), axis=1)[:, ends]
    P, N = tp[:, -1], fp[:, -1]
    with np.errstate(divide="ignore", invalid="ignore"):
        rec = tp / P[:, None]
        prec = tp / (tp + fp)
        drec = np.diff(np.concatenate([np.zeros((len(W), 1)), rec], axis=1), axis=1)
        ap = np.where(drec > 0, drec * np.nan_to_num(prec), 0.0).sum(1)
        tpr = rec
        fpr = fp / N[:, None]
        tpr0 = np.concatenate([np.zeros((len(W), 1)), tpr], axis=1)
        fpr0 = np.concatenate([np.zeros((len(W), 1)), fpr], axis=1)
        auc = (np.diff(fpr0, axis=1) * (tpr0[:, 1:] + tpr0[:, :-1]) / 2).sum(1)
    ap = np.where(P > 0, ap, np.nan)
    auc = np.where((P > 0) & (N > 0), auc, np.nan)
    return ap, auc


def ap_auc(y, s, w=None):
    """Point estimate for one class. y {0,1}, s scores, optional sample weights."""
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    order, ys, ends = _prep(y, s)
    W = np.ones((1, len(y))) if w is None else np.asarray(w, dtype=np.float64)[order][None]
    ap, auc = _ap_auc_from_sorted(ys, ends, W)
    return float(ap[0]), float(auc[0])


def per_class_metrics(Y, S, classes):
    """Y, S: [n, C]. NaN columns of S (class not predicted) -> NaN metrics."""
    out = {}
    for j, c in enumerate(classes):
        if np.isnan(S[:, j]).any():
            out[c] = {"ap": np.nan, "auroc": np.nan, "n_pos": int(Y[:, j].sum())}
            continue
        ap, auc = ap_auc(Y[:, j], S[:, j])
        out[c] = {"ap": ap, "auroc": auc, "n_pos": int(Y[:, j].sum()), "prevalence": float(Y[:, j].mean())}
    return out


def harmonic(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where((a + b) > 0, 2 * a * b / (a + b), np.nan)


def summarize(per_cls, groups):
    """groups: dict name -> list of classes. Returns dict of macro means."""
    out = {}
    for g, cls in groups.items():
        if not cls:
            continue
        out[f"mAP_{g}"] = float(np.nanmean([per_cls[c]["ap"] for c in cls])) if any(
            not np.isnan(per_cls[c]["ap"]) for c in cls) else float("nan")
        out[f"mAUROC_{g}"] = float(np.nanmean([per_cls[c]["auroc"] for c in cls])) if any(
            not np.isnan(per_cls[c]["auroc"]) for c in cls) else float("nan")
    return out


def bootstrap(Y, S, classes, subject_ids, groups, n_boot=1000, seed=0, ci=0.95, chunk=100,
              h_pairs=(("seen", "unseen"),)):
    """Patient-level bootstrap. Returns (per-class CI dict, aggregate CI dict, n_valid dict)."""
    rng = np.random.default_rng(seed)
    _, subj_idx = np.unique(np.asarray(subject_ids), return_inverse=True)
    n_subj = subj_idx.max() + 1
    C = len(classes)
    ap_all = np.full((n_boot, C), np.nan)
    auc_all = np.full((n_boot, C), np.nan)
    preps = [None if np.isnan(S[:, j]).any() else _prep(Y[:, j], S[:, j].astype(np.float64)) for j in range(C)]
    done = 0
    while done < n_boot:
        r = min(chunk, n_boot - done)
        counts = np.stack([np.bincount(rng.integers(0, n_subj, n_subj), minlength=n_subj) for _ in range(r)])
        Wrow = counts[:, subj_idx].astype(np.float64)                    # [r, n]
        for j, pr in enumerate(preps):
            if pr is None:
                continue
            order, ys, ends = pr
            ap, auc = _ap_auc_from_sorted(ys, ends, Wrow[:, order])
            ap_all[done:done + r, j] = ap
            auc_all[done:done + r, j] = auc
        done += r
    lo, hi = (1 - ci) / 2 * 100, (1 + ci) / 2 * 100

    def q(v):
        v = v[~np.isnan(v)]
        return (float(np.percentile(v, lo)), float(np.percentile(v, hi)), int(len(v))) if len(v) else (np.nan, np.nan, 0)

    per_ci = {}
    for j, c in enumerate(classes):
        a, b, na = q(ap_all[:, j])
        c1, c2, nc = q(auc_all[:, j])
        per_ci[c] = {"ap_ci": [a, b], "auroc_ci": [c1, c2], "n_valid_boot": min(na, nc)}
    cidx = {c: j for j, c in enumerate(classes)}
    agg = {}
    series = {}
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            for g, cls in groups.items():
                if not cls:
                    continue
                ii = [cidx[c] for c in cls]
                # a replicate counts only if every class of the group is defined in it (a class with no
                # positives in a replicate would otherwise silently drop out of the mean -> biased CI)
                pred_ok = [j for j in ii if preps[j] is not None]
                if not pred_ok:
                    continue
                series[f"mAP_{g}"] = np.mean(ap_all[:, pred_ok], axis=1)
                series[f"mAUROC_{g}"] = np.mean(auc_all[:, pred_ok], axis=1)
            for a, b in h_pairs:
                for m in ("mAP", "mAUROC"):
                    if f"{m}_{a}" in series and f"{m}_{b}" in series:
                        series[f"H_{m}_{a}_{b}"] = harmonic(series[f"{m}_{a}"], series[f"{m}_{b}"])
    for k, v in series.items():
        lo_, hi_, n = q(v)
        agg[k] = {"ci": [lo_, hi_], "n_valid_boot": n}
    return per_ci, agg


def point_summary(Y, S, classes, groups, h_pairs=(("seen", "unseen"),)):
    pc = per_class_metrics(Y, S, classes)
    sm = summarize(pc, groups)
    for a, b in h_pairs:
        for m in ("mAP", "mAUROC"):
            if f"{m}_{a}" in sm and f"{m}_{b}" in sm:
                sm[f"H_{m}_{a}_{b}"] = float(harmonic(np.array(sm[f"{m}_{a}"]), np.array(sm[f"{m}_{b}"])))
    return pc, sm
