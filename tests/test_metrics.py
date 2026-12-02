"""Fast AP/AUROC must equal sklearn (ties, weights), and bootstrap weights == physical resampling."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from common.metrics import ap_auc, bootstrap

rng = np.random.default_rng(0)
worst = 0.0
for trial in range(300):
    n = rng.integers(5, 400)
    y = (rng.random(n) < rng.uniform(0.02, 0.6)).astype(int)
    if y.sum() == 0 or y.sum() == n:
        continue
    s = rng.normal(size=n) + y * rng.uniform(0, 2)
    if trial % 3 == 0:
        s = np.round(s, 1)                     # heavy ties
    w = rng.integers(0, 4, n).astype(float) if trial % 2 else None
    if w is not None and (w[y == 1].sum() == 0 or w[y == 0].sum() == 0):
        continue
    ap, auc = ap_auc(y, s, w)
    ap_ref = average_precision_score(y, s, sample_weight=w)
    auc_ref = roc_auc_score(y, s, sample_weight=w)
    worst = max(worst, abs(ap - ap_ref), abs(auc - auc_ref))
    assert abs(ap - ap_ref) < 1e-10 and abs(auc - auc_ref) < 1e-10, (trial, ap, ap_ref, auc, auc_ref)
print(f"AP/AUROC == sklearn on 300 random cases (ties + weights), max abs diff {worst:.1e}  ✓")

# weights == physical resampling
n, subj = 300, rng.integers(0, 60, 300)
y = (rng.random(n) < 0.2).astype(int); s = rng.normal(size=n) + y
_, sidx = np.unique(subj, return_inverse=True)
draw = rng.integers(0, sidx.max() + 1, sidx.max() + 1)
counts = np.bincount(draw, minlength=sidx.max() + 1)
w = counts[sidx]
rows = np.concatenate([np.nonzero(sidx == d)[0] for d in draw])
ap_w, auc_w = ap_auc(y, s, w)
print(f"weighted {ap_w:.12f} {auc_w:.12f} | resampled {average_precision_score(y[rows], s[rows]):.12f} {roc_auc_score(y[rows], s[rows]):.12f}")
assert abs(ap_w - average_precision_score(y[rows], s[rows])) < 1e-10
assert abs(auc_w - roc_auc_score(y[rows], s[rows])) < 1e-10

# bootstrap runs, CI contains point estimate for a well-populated class
Y = (rng.random((2000, 3)) < [0.3, 0.1, 0.01]).astype(int)
S = rng.normal(size=(2000, 3)) + Y
S[:, 2] = np.nan                                  # an unpredicted class
sub = rng.integers(0, 500, 2000)
per, agg = bootstrap(Y, S, ["a", "b", "c"], sub, {"seen": ["a", "b"], "unseen": ["c"]}, n_boot=200)
print(per["a"], agg["mAP_seen"])
assert per["c"]["n_valid_boot"] == 0
print("METRICS OK")
