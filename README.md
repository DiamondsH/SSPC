# SSPC Training and Prediction Code

This is the reviewer-facing code package for **SSPC: Semantic-Structural Propagation Calibration for Multimodal Fake News Detection**.

The package intentionally contains only training, ablation, hyperparameter-search, and checkpoint prediction code. Visualization figures, plotting scripts, case studies, and raw LLM generations are not included.

## Contents

- `hyperparam_search_fusion_full.py`: main SSPC hyperparameter-training launcher used to reproduce the selected configuration search.
- `train_sspc.py`: single-run SSPC training entry point called by the launcher.
- `predict_sspc.py`: load a trained SSPC checkpoint and export predictions.
- `train_ablation.py`: train the Table 2 ablation variants.
- `run_appendix_seed_experiments.py`: run fixed multi-seed training using `configs/best_hyperparams.csv`.
- `hyperparam_search_fusion_full_ktdg.py`: optional training-only search over `K`, propagation iterations, and CPUG hidden size.
- `data/{twitter,pheme,weibo}/`: precomputed graph inputs and sanitized pseudo-label signals.

Older internal module names are retained only where `train_sspc.py` imports implementation components. See `docs/PAPER_CODE_MAP.md`.

## Data

Each dataset directory contains:

```text
TweetEmbeds.pt
TweetGraph.pt
dataforGCN_train.csv
dataforGCN_test.csv
pseudo_labels.csv
```

The original LLM raw responses are intentionally excluded. The provided `pseudo_labels.csv` files keep only the node id, `pseudo_label`, and `confidence`.

## Environment

Conda:

```bash
conda env create -f environment.yml
conda activate sspc
```

Pip users should install a PyTorch/PyG build matching their CUDA version, then run:

```bash
pip install -r requirements.txt
```

## Smoke Test

```bash
bash scripts/run_smoke_test.sh
```

This runs a 1-epoch CPU check on PHEME to verify imports, data loading, pseudo-label alignment, and the three SSPC phases.

## Train SSPC

Main hyperparameter-training launcher:

```bash
python hyperparam_search_fusion_full.py --dataset pheme --data-dir data --parallel 1
```

Single fixed-configuration run:

```bash
python train_sspc.py --dataset pheme --data-dir data --seed 42
```

Multi-seed training with the paper-run hyperparameters:

```bash
python run_appendix_seed_experiments.py --datasets pheme twitter weibo --seeds 42 43 44 45 46
```

## Predict

After training, export predictions from a checkpoint:

```bash
python predict_sspc.py \
  --dataset pheme \
  --data-dir data \
  --checkpoint checkpoints/pheme/sspc_best.pt \
  --split test \
  --output predictions_pheme_test.csv
```

The prediction CSV includes node id, split, gold label when available, predicted label, label probabilities, and the CPUG gate value.

## Ablations

```bash
bash scripts/run_ablation.sh pheme
```

Ablation modes:

- `full`: full SSPC
- `wo_lgr`: original graph, no LGR
- `wo_cpug`: no learned propagation utility gate
- `wo_scgc`: no semantic-structural conflict feature or coupling loss
