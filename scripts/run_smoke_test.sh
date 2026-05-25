#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python train_sspc.py \
  --dataset pheme \
  --data-dir data \
  --seed 42 \
  --epochs 1 \
  --gate-epochs 1 \
  --k-folds 2 \
  --device cpu \
  --log-dir train_log_smoke \
  --ckpt-dir checkpoints_smoke \
  --no-save-checkpoint
