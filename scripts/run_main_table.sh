#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

python run_appendix_seed_experiments.py \
  --datasets ${DATASETS:-pheme twitter weibo} \
  --seeds ${SEEDS:-42 43 44 45 46} \
  --data-dir data
