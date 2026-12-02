#!/usr/bin/env bash
# End-to-end pipeline on a synthetic MIMIC-like world (CPU, a few minutes).
# Usage: bash tests/run_synthetic_e2e.sh [/tmp/zsxr_synth] [path/to/CheXFound] [path/to/CheXzero]
set -euo pipefail
cd "$(dirname "$0")/.."
R=${1:-/tmp/zsxr_synth}
CF=${2:-../CheXFound}
CZ=${3:-../CheXzero}
C=$R/synth.yaml
rm -rf "$R"
step() { echo; echo "==================== $* ===================="; }

step "unit tests"
CHEXFOUND_REPO=$CF python tests/test_vit_equivalence.py 2>/dev/null | tail -1
python tests/test_metrics.py | tail -1
python tests/test_protocol_static.py | tail -1

step "synthetic world"
python tests/make_synthetic.py --root "$R" --chexfound_repo "$CF" 2>/dev/null | tail -1

step "1 build_splits / 2 preprocess / 3 text"
python -m data.build_splits --config $C 2>&1 | grep -E "overlap|written|cross-check"
python -m data.preprocess_images --config $C 2>&1 | grep -E "done|order"
python -m data.precompute_text --config $C 2>&1 | grep -E "saved"

step "6 train (main) + sanity 9"
python train.py --config $C 2>&1 | grep -E "R1 ok|R2 ok|sanity 9|EPOCH|STATUS" | cut -c1-160

step "resume across interruptions"
for i in $(seq 1 10); do
  python train.py --config $C --opts experiment.name=resume train.max_runtime_hours=0.003 sanity.random_eval=false 2>&1 \
    | grep -E "RESUMED|STATUS" | cut -c1-140 || true
  grep -q '"complete"' "$R/runs/resume/seed0/status.json" 2>/dev/null && break
done
grep -q '"complete"' "$R/runs/resume/seed0/status.json"

step "DDP (2 procs, gloo)"
torchrun --nproc_per_node=2 train.py --config $C --opts experiment.name=ddp train.grad_accum=2 train.num_workers=0 \
  eval.num_workers=0 sanity.random_eval=false 2>&1 | grep -E "world=|EPOCH 3|STATUS" | cut -c1-140

step "DDP benchmark + DDP sanity 8 (used to crash in the inference gather)"
torchrun --nproc_per_node=2 train.py --config $C --opts experiment.name=bench train.benchmark_steps=3 \
  train.num_workers=0 eval.num_workers=0 2>&1 | grep -E "\[benchmark\]|STATUS" | cut -c1-140
test -f $R/runs/bench/seed0/benchmark.json && echo "benchmark.json written  ✓"
torchrun --nproc_per_node=2 train.py --config $C --opts experiment.name=s8ddp sanity.overfit_n=16 \
  sanity.overfit_steps=6 train.num_workers=0 eval.num_workers=0 2>&1 | grep -E "sanity 8\] loss|STATUS" | cut -c1-140
test -f $R/runs/s8ddp/seed0/sanity8_overfit.json && echo "sanity8_overfit.json written  ✓"

step "early stopping: stops, marks the run finished, a re-launch does not train further"
ES="experiment.name=es train.stage1.epochs=1 train.stage2.epochs=6 train.early_stop.patience=1 \
    train.early_stop.min_epochs=2 train.early_stop.min_delta=0.5 sanity.random_eval=false"
python train.py --config $C --opts $ES 2>&1 | grep -E "EARLY STOP|STATUS" | cut -c1-140
N1=$(python -c "import json;print(len(json.load(open('$R/runs/es/seed0/history.json'))))")
python train.py --config $C --opts $ES 2>&1 | grep -E "RESUMED|EPOCH|STATUS" | cut -c1-140
N2=$(python -c "import json;print(len(json.load(open('$R/runs/es/seed0/history.json'))))")
[ "$N1" = "$N2" ] && echo "re-launch after early stop trained 0 extra epochs ($N1 == $N2)  ✓" || { echo "EXTRA EPOCHS $N1 -> $N2"; exit 1; }
python -c "import json;d=json.load(open('$R/runs/es/seed0/status.json'));assert d['early_stopped'] and d['status']=='complete';print('status.json: early_stopped, complete  ✓')"

step "resume guard: a different model config must not silently resume someone else's last.pt"
OUT=$(python train.py --config $C --opts experiment.name=resume model.fusion.layers=3 sanity.random_eval=false 2>&1 || true)
echo "$OUT" | grep -q "Refusing to resume" && echo "resume refused (different model.fusion.layers)  ✓" \
  || { echo "resume guard did not fire"; exit 1; }

step "8 predict + eval (lock)"
python predict.py --config $C --split test 2>&1 | grep wrote
P=$(ls $R/runs/synth_main/seed0/predictions/test_*.parquet | head -1)
python eval_test.py --config $C --pred "$P" --run_name ours --broadcast 2>&1 | grep -E "mAP_seen|mAP_unseen |H_mAP|broadcast"
if python eval_test.py --config $C --pred "$P" --run_name ours >/dev/null 2>&1; then echo "LOCK FAILED"; exit 1; else echo "second test evaluation blocked (R5)  ✓"; fi

step "7 proxy selection"
python select_proxy.py train --config $C --grid loss.gamma_neg=2,4 --opts sanity.random_eval=false 2>&1 | grep -E "STATUS" | head -4
python select_proxy.py posthoc --config $C --grid loss.gamma_neg=2,4 --opts sanity.random_eval=false 2>&1 | grep table
python select_proxy.py select --config $C --grid loss.gamma_neg=2,4 --opts sanity.random_eval=false 2>&1 | grep BEST

step "baselines + tables"
if [ -d "$CZ" ]; then
  python - <<EOF
import sys, torch; sys.path.insert(0, "$CZ")
from model import CLIP
m = CLIP(512, 224, 2, 64, 32, 77, 49408, 64, 2, 2); torch.save(m.state_dict(), "$R/fake_chexzero.pt")
EOF
  python -m baselines.chexzero_eval --config $C --chexzero_repo "$CZ" --ckpts $R/fake_chexzero.pt --num_workers 0 2>&1 | grep wrote
  python eval_test.py --config $C --pred $R/runs/baselines/B1_chexzero/test_chexzero_raw.parquet --run_name B1 2>&1 | grep mAUROC_seen
fi
python -m baselines.chexfound_supervised extract --config $C --opts eval.num_workers=0 2>&1 | grep -c feats
python -m baselines.chexfound_supervised fit --config $C --epochs 3 2>&1 | grep best
python eval_test.py --config $C --pred $R/runs/baselines/B4_chexfound_supervised/test_B4.parquet --run_name B4 2>&1 | grep mAUROC_seen
python -m analysis.make_tables --out $R/tables --run "Ours=$R/runs/synth_main/seed*/predictions/eval_*/metrics_summary.json" \
  --run "B4=$R/runs/baselines/B4_chexfound_supervised/eval_*/metrics_summary.json" 2>&1 | tail -3 | cut -c1-120

step "all views (data.views=all): splits, HDF5, train, resume guard, predict, eval by view"
AV="data.views=all paths.splits_dir=$R/work_all/splits paths.h5_dir=$R/work_all/h5 paths.image_index_csv=$R/work_all/splits/image_index.csv"
python -m data.build_splits --config $C --opts $AV 2>&1 | grep -E "data.views|rows=|rare \(" | cut -c1-170
python - <<PYEOF
import json, pandas as pd
fa = pd.read_csv("$R/work_all/splits/train_frontal.csv"); ff = pd.read_csv("$R/work/splits/train_frontal.csv")
sa, sf = json.load(open("$R/work_all/splits/class_stats.json")), json.load(open("$R/work/splits/class_stats.json"))
assert (fa["frontal_rule"] == 0).any() and len(fa) > len(ff), "no lateral rows in the all-views split"
assert set(ff["dicom_id"]) <= set(fa["dicom_id"]), "all-views split lost frontal rows"
assert sa["rare"] == sf["rare"] and sa["base"] == sf["base"], "rare/base changed with the views"
assert sa["n_train_frontal"] == len(fa) and sa["views"] == "all"
t = pd.read_csv("$R/work_all/splits/test_frontal.csv"); lab = pd.read_csv("$R/work_all/splits/test_labels_frontal.csv")
assert (t["dicom_id"].values == lab["dicom_id"].values).all()
print(f"all-views split: train {len(fa)} rows ({int((fa.frontal_rule==0).sum())} lateral/other) vs frontal {len(ff)}; "
      f"rare/base unchanged  ✓")
PYEOF
python -m data.preprocess_images --config $C --opts $AV 2>&1 | grep -E "done|order"
OUT=$(python train.py --config $C --opts $AV experiment.name=resume sanity.random_eval=false 2>&1 || true)
echo "$OUT" | grep -q "Refusing to resume" && echo "frontal last.pt not resumed on all-views data  ✓" \
  || { echo "views not part of the resume guard"; exit 1; }
python train.py --config $C --opts $AV experiment.name=allviews sanity.random_eval=false 2>&1 | grep -E "EPOCH|STATUS" | cut -c1-140
python predict.py --config $C --split test --opts $AV experiment.name=allviews 2>&1 | grep wrote
P=$(ls $R/runs/allviews/seed0/predictions/test_*.parquet | head -1)
python eval_test.py --config $C --pred "$P" --run_name ours_allviews --opts $AV 2>&1 | grep -E "test images|by view|mAUROC_seen "
python -c "import json;d=json.load(open('$R/runs/allviews/seed0/predictions/eval_ours_allviews/metrics_summary.json'));assert set(d['by_view'])=={'frontal','lateral_other'};print('by_view summary written  ✓')"

echo; echo "E2E OK"
