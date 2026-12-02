# ZSXR: Zero-Shot Chest X-ray Classification

Zero-shot classification of 45 chest X-ray findings on MIMIC-CXR. A LoRA-tuned **CheXFound ViT-L** image encoder is paired with a frozen **CXR-BERT** text encoder. 40 findings are seen during training and 5 are held out entirely: **Hilum, Scoliosis, Bulla, Cardiomyopathy, Osteopenia**.

![Pipeline](docs/pipeline.png)

## Highlights

- **Report cleaning.** Free-text reports are cleaned with regex rules (91% of edits), then a Qwen2.5-14B keep/drop/trim pass (9%), then a safety verifier that keeps a sentence whenever it is unsure. 23.7% of sentences are dropped, 11.9% trimmed, none added. Mean length goes from 65.6 to 53.0 words, and 43 of 45 findings are kept.
- **Model.** CheXFound ViT-L with LoRA, frozen CXR-BERT with a small adapter, and dual-branch scoring (global and fusion).
- **Training.** ASL loss plus report alignment, two stages, EMA, on Kaggle 2×T4.
- **Inference.** Frontal and lateral views combined (0.8 / 0.2), averaged over 6 prompt pairs.
- **Scoliosis add-on.** Vertebra segmentation (CXAS) gives a spine-centre-distance (SCD) signal that is rank-averaged with the model score.

## Data

| | |
|---|---|
| Reports | 227,835 |
| X-rays | 377,110 |
| Train / Val / Test images | 258,871 / 39,293 / 78,946 |
| Findings | 45 (40 seen, 5 unseen) |

MIMIC-CXR requires credentialed access on PhysioNet. **No data or model weights are included in this repository.**

## Results (test set)

| Metric | FINAL | FINAL + SCD | SCD only |
|---|---|---|---|
| mAP seen | 0.2670 | 0.2670 | 0.2670 |
| mAP unseen | 0.0840 | 0.0882 | 0.0898 |
| H-mAP | 0.1278 | 0.1326 | 0.1249 |
| mAUROC seen | 0.8478 | 0.8478 | 0.8478 |
| mAUROC unseen | 0.7394 | 0.7636 | 0.7781 |

Per-class AUROC on unseen findings: Bulla 0.879, Cardiomyopathy 0.840, Hilum 0.610, Osteopenia 0.882 (95% CI 0.847 to 0.912). Scoliosis is 0.486 (FINAL), 0.607 (FINAL + SCD) and 0.679 (SCD only).

## Repository layout

| Path | Purpose |
|---|---|
| `configs/` | All paths and hyperparameters (`base.yaml`, Kaggle T4×2 overrides, proxy folds) |
| `data/` | Split building, image preprocessing to HDF5, prompts, report captions, text cache |
| `models/` | CheXFound ViT, LoRA, text adapter, fusion, full zero-shot model |
| `losses/` | ASL loss and distillation |
| `train.py` | Two-stage training with EMA, resume and DDP |
| `predict.py`, `predict_v2.py` | Predictions from a checkpoint (no labels needed) |
| `eval_test.py` | The only place test labels are read, guarded by a lock |
| `select_proxy.py` | Hyperparameter selection on proxy folds of the seen classes |
| `baselines/` | CheXzero, CXR-CML adapter, supervised CheXFound |
| `analysis/` | Ensembling, scoring, spine-centre distance, Hilum label audit, tables |
| `common/` | Config, metrics (AP, AUROC, patient-level bootstrap), protocol guards |
| `tests/` | Metric, protocol and ViT-equivalence tests, synthetic end-to-end run |

## Evaluation protocol

`common/protocol.py` enforces the rules in code: no test labels during training or selection, subject-level split with no overlap, and a single test evaluation per frozen configuration. The run stops if a rule is violated.

## Quick start

```bash
pip install -r requirements.txt
python -m data.build_splits      --config configs/kaggle_t4x2.yaml
python -m data.preprocess_images --config configs/kaggle_t4x2.yaml
python -m data.precompute_text   --config configs/kaggle_t4x2.yaml
torchrun --nproc_per_node=2 train.py --config configs/kaggle_t4x2.yaml
python predict.py   --config configs/kaggle_t4x2.yaml
python eval_test.py --config configs/kaggle_t4x2.yaml --pred <predictions.parquet> --run_name final
```

Paths in `configs/base.yaml` point to Kaggle input folders. Edit them for your own machine. A CPU-only synthetic run (`bash tests/run_synthetic_e2e.sh`) checks the whole pipeline without real data.

## Requirements

You need the CheXFound ViT-L checkpoint and the CXR-BERT-general model from Hugging Face. The CheXzero baseline needs the CheXzero repository and its checkpoints. The scoliosis add-on needs CXAS.

## Future work

- Better results for Scoliosis and Hilum with stronger anatomy-based cues
- Raise mAP, especially on unseen findings
- More human involvement in report cleaning for higher-quality training reports
- Pretrained VLM representations for low-label prognosis, such as lung cancer response (LoRA on small labelled sets)
- Text prompts and segmentation-derived cues as extra supervision

## Author

Rejaul Islam Shanto, Research Assistant, Medical AI Research Group, North South University, Dhaka.
Contact: rejaul.shanto@northsouth.edu
