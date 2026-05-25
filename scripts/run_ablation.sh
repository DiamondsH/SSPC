#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET="${1:-pheme}"
SEED="${2:-42}"

for mode in full wo_lgr wo_cpug wo_scgc; do
  python train_ablation.py \
    --dataset "${DATASET}" \
    --data-dir data \
    --ablation-mode "${mode}" \
    --seed "${SEED}" \
    --no-save-checkpoint
done
