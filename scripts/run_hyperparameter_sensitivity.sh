#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

DATASET="${1:-pheme}"
PARALLEL="${2:-1}"

python hyperparam_search_fusion_full.py \
  --dataset "${DATASET}" \
  --parallel "${PARALLEL}" \
  --resume
