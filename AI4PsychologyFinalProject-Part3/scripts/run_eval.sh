#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
: "${CUDA_VISIBLE_DEVICES:?Specify an available GPU}"
.venv/bin/python -u -m part3.evaluate
